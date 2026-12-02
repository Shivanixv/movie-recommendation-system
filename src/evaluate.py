from src.recommender import MovieRecommender

if __name__ == "__main__":
    recommender = MovieRecommender()
    title = "Toy Story (1995)" if "Toy Story (1995)" in recommender.movie_titles else recommender.movie_titles[0]
    print(f"Recommendations for {title}:")
    print(recommender.recommend(title, n=10).to_string(index=False))
