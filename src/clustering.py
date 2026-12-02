from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler

def add_movie_clusters(movies, ratings, n_clusters=8, random_state=42):
    """Return a copy of movies with K-Means cluster labels.

    Features combine TF-IDF genre vectors with each movie's average rating
    and log-transformed rating count. These are descriptive similarity groups,
    not predictions of movie quality.
    """
    result = movies.copy()
    stats = ratings.groupby("movieId")["rating"].agg(
        average_rating="mean",
        rating_count="count"
    ).reset_index()

    result = result.merge(stats, on="movieId", how="left")
    result["average_rating"] = result["average_rating"].fillna(ratings["rating"].mean())
    result["rating_count"] = result["rating_count"].fillna(0)
    result["log_rating_count"] = np.log1p(result["rating_count"])

    vectorizer = TfidfVectorizer(token_pattern=r"[^|]+")
    genre_features = vectorizer.fit_transform(
        result["genres"].fillna("").replace("(no genres listed)", "")
    ).toarray()

    numeric = result[["average_rating", "log_rating_count"]].to_numpy()
    numeric = StandardScaler().fit_transform(numeric)

    # Give genre information the main influence, with rating statistics as context.
    features = np.hstack([genre_features, numeric * 0.35])
    cluster_count = min(n_clusters, len(result))
    model = KMeans(n_clusters=cluster_count, random_state=random_state, n_init=10)
    result["cluster"] = model.fit_predict(features)
    return result
