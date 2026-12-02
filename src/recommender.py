from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from src.download_data import main as download_data

class MovieRecommender:
    def __init__(self):
        folder = Path(__file__).resolve().parents[1] / "data" / "ml-latest-small"
        if not (folder / "movies.csv").exists():
            download_data()
        self.movies = pd.read_csv(folder / "movies.csv")
        ratings = pd.read_csv(folder / "ratings.csv")
        self.movies["genres"] = self.movies["genres"].fillna("").replace("(no genres listed)", "")
        self.movies["title"] = self.movies["title"].fillna("Unknown")
        vectorizer = TfidfVectorizer(token_pattern=r"[^|]+")
        genre_features = vectorizer.fit_transform(self.movies["genres"])
        self.content_similarity = cosine_similarity(genre_features)
        rating_matrix = ratings.pivot_table(index="movieId", columns="userId", values="rating", fill_value=0)
        self.rating_movie_ids = rating_matrix.index.to_list()
        self.collab_similarity = cosine_similarity(rating_matrix)
        self.collab_lookup = {mid: i for i, mid in enumerate(self.rating_movie_ids)}
        self.movie_lookup = {mid: i for i, mid in enumerate(self.movies["movieId"])}
        self.movie_titles = sorted(self.movies["title"].unique().tolist())

    def recommend(self, title, n=10, method="hybrid"):
        selected = self.movies[self.movies["title"] == title].iloc[0]
        movie_id = int(selected["movieId"])
        idx = self.movie_lookup[movie_id]
        content_scores = self.content_similarity[idx].copy()
        collab_scores = np.zeros(len(self.movies))
        if movie_id in self.collab_lookup:
            row = self.collab_similarity[self.collab_lookup[movie_id]]
            for other_id, score in zip(self.rating_movie_ids, row):
                if other_id in self.movie_lookup:
                    collab_scores[self.movie_lookup[other_id]] = score
        if method == "content":
            scores = content_scores
        elif method == "collaborative":
            scores = collab_scores
        else:
            scores = 0.5 * content_scores + 0.5 * collab_scores
        scores[idx] = -1
        result = self.movies[["title", "genres"]].copy()
        result["score"] = scores
        return result.sort_values("score", ascending=False).head(n).reset_index(drop=True)
