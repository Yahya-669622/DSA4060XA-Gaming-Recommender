from pathlib import Path
import sys

import pandas as pd
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.recommender import (  # noqa: E402
    GamingRecommenderSuite,
    build_interaction_table,
    load_raw_steam_data,
)

st.set_page_config(
    page_title="DSA 4060XA Gaming Recommender",
    page_icon="🎮",
    layout="wide",
)

st.title("DSA 4060XA: Personalized Gaming Recommender System")
st.caption(
    "Steam Video Games (steam-200k / archive.zip) • Popularity Baseline, "
    "Item-Based Collaborative Filtering & TruncatedSVD"
)


@st.cache_resource(show_spinner="Training recommender models...")
def load_suite_from_upload(file_bytes: bytes, file_name: str):
    tmp_path = REPO_ROOT / f"_uploaded_{file_name}"
    tmp_path.write_bytes(file_bytes)
    try:
        raw_df = load_raw_steam_data(str(tmp_path))
    finally:
        if tmp_path.exists():
            tmp_path.unlink()
    interactions_df, stats = build_interaction_table(raw_df)
    suite = GamingRecommenderSuite(interactions_df=interactions_df, n_components=32)
    return interactions_df, stats, suite


uploaded_file = st.file_uploader(
    "Upload steam-200k.csv or archive.zip to run recommendations",
    type=["csv", "zip"],
)

if uploaded_file is None:
    st.info(
        "Upload **steam-200k.csv** or **archive.zip** above to load the interaction matrix "
        "and generate personalized Top-N game recommendations."
    )
    st.stop()

interactions_df, stats, suite = load_suite_from_upload(
    uploaded_file.getvalue(), uploaded_file.name
)

col1, col2, col3, col4 = st.columns(4)
col1.metric("Unique Users", f"{int(stats['n_users']):,}")
col2.metric("Unique Games", f"{int(stats['n_items']):,}")
col3.metric("Cleaned Interactions", f"{int(stats['n_interactions']):,}")
col4.metric("Matrix Sparsity", f"{stats['sparsity'] * 100:.2f}%")

sample_users = [197293813, 81258000, 258806371, 89161051, 62990992]
available_samples = [u for u in sample_users if u in set(interactions_df["user_id"])]
default_users = available_samples or list(interactions_df["user_id"].unique()[:5])

st.sidebar.header("Recommendation Controls")
selected_sample = st.sidebar.selectbox("Preset User ID", options=default_users)
custom_uid_text = st.sidebar.text_input("Or Enter Custom User ID (optional)", value="")

if custom_uid_text.strip():
    try:
        active_user = int(custom_uid_text.strip())
    except ValueError:
        st.sidebar.error("Custom User ID must be an integer; using preset user.")
        active_user = int(selected_sample)
else:
    active_user = int(selected_sample)

model_choice = st.sidebar.selectbox(
    "Recommender Model",
    options=["TruncatedSVD", "Popularity Baseline", "Item-Based CF"],
)
top_n = st.sidebar.slider("Top-N Recommendations", min_value=5, max_value=10, value=5, step=1)

st.subheader(f"Player History — User `{active_user}`")
u_hist = interactions_df[interactions_df["user_id"] == active_user].sort_values(
    "interaction_score", ascending=False
)
if u_hist.empty:
    st.warning(
        "No prior interactions found for this user ID (cold-start user). "
        "Falling back to community popularity recommendations."
    )
else:
    st.dataframe(
        u_hist[["game_title", "purchased", "hours_played", "interaction_score"]]
        .head(10)
        .rename(
            columns={
                "game_title": "Game Title",
                "purchased": "Owned",
                "hours_played": "Hours Played",
                "interaction_score": "Interaction Score",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

st.subheader(f"Top-{top_n} Recommendations ({model_choice})")
recs = suite.recommend(active_user, model_name=model_choice, top_n=top_n)
rec_rows = []
for rank, game in enumerate(recs, start=1):
    pop_row = suite.popularity_df.loc[suite.popularity_df["game_title"] == game, "num_users"]
    steam_users = int(pop_row.iloc[0]) if not pop_row.empty else 0
    explanation = suite.explain_recommendation(active_user, game, model_name=model_choice)
    rec_rows.append(
        {
            "Rank": rank,
            "Recommended Game": game,
            "Steam Users": steam_users,
            "Why Recommended": explanation,
        }
    )

st.dataframe(pd.DataFrame(rec_rows), use_container_width=True, hide_index=True)
