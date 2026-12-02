import streamlit as st
from src.recommender import MovieRecommender

st.set_page_config(page_title="MovieMatch", page_icon="🎬", layout="wide")

@st.cache_resource
def load_model():
    return MovieRecommender()

st.title("🎬 MovieMatch")
st.caption("Movie recommendations and K-Means movie groups using genres and user-rating patterns.")

try:
    model = load_model()
except Exception as e:
    st.error(f"Could not load the dataset: {e}")
    st.info("Run `python -m pip install -r requirements.txt`, then `python -m src.download_data`, and restart the app.")
    st.stop()

movie = st.selectbox("Choose a movie you like", model.movie_titles)
method_label = st.radio(
    "Recommendation method",
    ["Hybrid", "Content-based", "Collaborative filtering", "K-Means cluster"],
    horizontal=True
)
method = {
    "Hybrid": "hybrid",
    "Content-based": "content",
    "Collaborative filtering": "collaborative",
    "K-Means cluster": "cluster"
}[method_label]
count = st.slider("Number of recommendations", 5, 15, 10)

if st.button("Recommend movies", type="primary"):
    cluster_id = model.get_movie_cluster(movie)
    st.info(f"**K-Means group:** Cluster {cluster_id}")
    results = model.recommend(movie, n=count, method=method)
    st.subheader(f"Recommendations based on {movie}")
    if results.empty:
        st.warning("No recommendations found. Try another movie.")
    else:
        for _, row in results.iterrows():
            with st.container(border=True):
                st.markdown(f"**{row['title']}**")
                st.caption(f"Genres: {row['genres']}  |  Similarity/group score: {row['score']:.3f}")

with st.expander("Explore K-Means movie groups"):
    st.write("K-Means groups movies using genre information, average user rating, and rating count.")
    st.dataframe(model.get_cluster_summary(), use_container_width=True)

with st.expander("How this project works"):
    st.markdown("""
    - **Content-based filtering:** TF-IDF represents movie genres; cosine similarity compares genre profiles.
    - **Collaborative filtering:** compares movies using patterns in user ratings.
    - **K-Means clustering:** groups movies using genre vectors and rating statistics.
    - **Hybrid recommendation:** combines content-based and collaborative similarity scores.
    """)
