# MovieMatch — Hybrid Movie Recommendation System

A Python machine-learning project that recommends movies using content-based filtering and collaborative filtering, with an interactive Streamlit interface.

## Features
- Genre-based recommendations using TF-IDF and cosine similarity.
- Rating-pattern recommendations using item-item collaborative filtering.
- Hybrid recommendations combining both similarity scores.
- Interactive Streamlit app.

## Technologies
Python, Pandas, NumPy, Scikit-learn, SciPy, Streamlit.

## Dataset
Uses the public MovieLens latest-small dataset from GroupLens. It is downloaded automatically when the app first runs; the dataset is not stored in this repository.

## Setup (Windows)
Open CMD inside the project folder and run:

```bash
python -m pip install -r requirements.txt
python -m src.download_data
python -m streamlit run app.py
```

Open the Local URL shown in CMD, usually http://localhost:8501.

To print a sample recommendation list:

```bash
python -m src.evaluate
```

## How it works
1. **Content-based filtering:** TF-IDF converts movie genres into numerical vectors; cosine similarity compares those vectors.
2. **Collaborative filtering:** creates a movie-user ratings matrix and compares movies based on user-rating patterns.
3. **Hybrid filtering:** averages the content and collaborative similarity scores (50% each).

 
