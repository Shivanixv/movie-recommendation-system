from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from src.download_data import main as download_data
from src.clustering import add_movie_clusters

class MovieRecommender:
    def __init__(self):
        folder = Path(__file__).resolve().parents[1] / "data" / "ml-latest-small"
        if not (folder / "movies.csv").exists() or not (folder / "ratings.csv").exists():
            download_data()

        self.movies = pd.read_csv(folder / "movies.csv")
        self.ratings = pd.read_csv(folder / "ratings.csv")
        self.movies["genres"] = self.movies["genres"].fillna("").replace("(no genres listed)", "")
        self.movies["title"] = self.movies["title"].fillna("Unknown")

        # Content-based similarity from movie genres.
        vectorizer = TfidfVectorizer(token_pattern=r"[^|]+")
        genre_features = vectorizer.fit_transform(self.movies["genres"])
        self.content_similarity = cosine_similarity(genre_features)

        # Item-item collaborative similarity from user-rating patterns.
        rating_matrix = self.ratings.pivot_table(
            index="movieId", columns="userId", values="rating", fill_value=0
        )
        self.rating_movie_ids = rating_matrix.index.to_list()
        self.collab_similarity = cosine_similarity(rating_matrix)
        self.collab_lookup = {mid: i for i, mid in enumerate(self.rating_movie_ids)}
        self.movie_lookup = {mid: i for i, mid in enumerate(self.movies["movieId"])}

        # K-Means clusters combine genre features and rating statistics.
        self.clustered_movies = add_movie_clusters(self.movies, self.ratings)
        self.cluster_lookup = {
            int(row.movieId): int(row.cluster)
            for row in self.clustered_movies[["movieId", "cluster"]].itertuples(index=False)
        }
        self.movie_titles = sorted(self.movies["title"].unique().tolist())

    def recommend(self, title, n=10, method="hybrid"):
        matches = self.movies[self.movies["title"] == title]
        if matches.empty:
            return pd.DataFrame(columns=["title", "genres", "score"])
        movie_id = int(matches.iloc[0]["movieId"])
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
        elif method == "cluster":
            selected_cluster = self.cluster_lookup[movie_id]
            scores = np.array([
                1.0 if self.cluster_lookup.get(int(mid), -1) == selected_cluster else 0.0
                for mid in self.movies["movieId"]
            ])
        else:
            scores = 0.5 * content_scores + 0.5 * collab_scores

        scores[idx] = -1
        result = self.movies[["movieId", "title", "genres"]].copy()
        result["score"] = scores
        result = result.sort_values("score", ascending=False).head(n).reset_index(drop=True)
        return result.drop(columns=["movieId"])

    def get_movie_cluster(self, title):
        row = self.clustered_movies[self.clustered_movies["title"] == title].iloc[0]
        return int(row["cluster"])

    def get_cluster_summary(self):
        return (
            self.clustered_movies.groupby("cluster")
            .agg(
                movie_count=("movieId", "count"),
                average_rating=("average_rating", "mean"),
                common_genres=("genres", lambda x: ", ".join(
                    pd.Series("|".join(x).split("|")).replace("", np.nan).dropna().value_counts().head(3).index
                ))
            )
            .reset_index()
        )
