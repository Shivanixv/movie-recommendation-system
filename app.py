import streamlit as st
from src.recommender import MovieRecommender

st.set_page_config(page_title="MovieMatch", page_icon="🎬", layout="wide")

@st.cache_resource
def load_model():
    return MovieRecommender()

st.title("🎬 MovieMatch")
st.caption("Hybrid movie recommendations using genres and user-rating patterns.")
try:
    model = load_model()
except Exception as e:
    st.error(f"Could not load the dataset: {e}")
    st.info("Run `python -m src.download_data` and restart the app.")
    st.stop()

movie = st.selectbox("Choose a movie you like", model.movie_titles)
method_label = st.radio("Recommendation method", ["Hybrid", "Content-based", "Collaborative filtering"], horizontal=True)
method = {"Hybrid":"hybrid", "Content-based":"content", "Collaborative filtering":"collaborative"}[method_label]
count = st.slider("Number of recommendations", 5, 15, 10)
if st.button("Recommend movies", type="primary"):
    results = model.recommend(movie, n=count, method=method)
    st.subheader(f"Recommendations based on {movie}")
    for _, row in results.iterrows():
        with st.container(border=True):
            st.markdown(f"**{row['title']}**")
            st.caption(f"Genres: {row['genres']}  |  Similarity score: {row['score']:.3f}")

with st.expander("How this project works"):
    st.write("Content-based filtering compares movie genres using TF-IDF and cosine similarity.")
    st.write("Collaborative filtering compares movies using user-rating patterns.")
    st.write("Hybrid mode combines both similarity scores.")
