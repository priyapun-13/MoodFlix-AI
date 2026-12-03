
import os
import joblib
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from rapidfuzz import process


# ==========================================================
# Project Paths
# ==========================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(
    BASE_DIR,
    "data",
    "merged_movies.csv"
)

TFIDF_MATRIX_PATH = os.path.join(
    BASE_DIR,
    "models",
    "tfidf_matrix.pkl"
)

print("Recommender module loaded")

# ==========================================================
# Load Dataset
# ==========================================================

print("Loading dataset...")

movies = pd.read_csv(DATA_PATH)

print(f"Movies Loaded : {len(movies)}")

# ==========================================================
# Clean Dataset
# ==========================================================

text_columns = [
    "title",
    "ml_genres",
    "tmdb_genres",
    "keywords",
    "overview",
    "cast",
    "director",
    "tags"
]

for col in text_columns:
    if col in movies.columns:
        movies[col] = movies[col].fillna("").astype(str)

numeric_columns = [
    "vote_average",
    "average_rating",
    "popularity",
    "runtime"
]

for col in numeric_columns:
    if col in movies.columns:
        movies[col] = movies[col].fillna(0)

# ==========================================================
# Load Similarity Matrix
# ==========================================================
# ==========================================================
# Load TF-IDF Matrix
# ==========================================================

print("Loading TF-IDF matrix...")

feature_vectors = joblib.load(TFIDF_MATRIX_PATH)

if len(movies) != feature_vectors.shape[0]:
    raise ValueError(
        "Dataset and TF-IDF matrix size mismatch."
    )

print("TF-IDF Matrix Loaded:", feature_vectors.shape)

# ==========================================================
# Validate Dataset
# ==========================================================

if len(movies) != feature_vectors.shape[0]:

    raise ValueError(
        f"""
Dataset contains {len(movies)} movies.

TF-IDF matrix contains {feature_vectors.shape[0]} movies.

Please regenerate tfidf_matrix.pkl.
"""
    )

print("Dataset validation successful.")

# ==========================================================
# Get Closest Movie Title
# ==========================================================

def get_close_match(movie_name: str, score_cutoff: int = 60):
    """
    Returns the closest matching movie title from the dataset.

    Parameters
    ----------
    movie_name : str
        Movie name entered by the user.

    score_cutoff : int
        Minimum similarity score.

    Returns
    -------
    str | None
    """

    if not movie_name.strip():
        return None

    titles = movies["title"].tolist()

    match = process.extractOne(
        movie_name,
        titles,
        score_cutoff=score_cutoff
    )

    if match is None:
        return None

    return match[0]

# ==========================================================
# Recommend Movies
# ==========================================================

def recommend(movie_name: str, limit: int = 10):

    matched_movie = get_close_match(movie_name)

    if matched_movie is None:
        return []

    movie_index = movies[movies["title"] == matched_movie].index[0]

    # Get the selected movie's TF-IDF vector
    movie_vector = feature_vectors[movie_index]

    # Calculate cosine similarity with all movies
    distances = cosine_similarity(
        movie_vector,
        feature_vectors
    ).flatten()

    # Sort movies by similarity
    similar_movies = sorted(
        list(enumerate(distances)),
        key=lambda x: x[1],
        reverse=True
    )

    recommendations = []
    seen_titles = set()

    for index, score in similar_movies:

        row = movies.iloc[index]

        if row["title"] == matched_movie:
            continue

        if row["title"] in seen_titles:
            continue

        seen_titles.add(row["title"])

        recommendations.append({

            "movieId": row.get("movieId", ""),
            "title": row.get("title", ""),
            "ml_genres": row.get("ml_genres", ""),
            "tmdb_genres": row.get("tmdb_genres", ""),
            "vote_average": float(row.get("vote_average", 0)),
            "average_rating": float(row.get("average_rating", 0)),
            "popularity": float(row.get("popularity", 0)),
            "runtime": row.get("runtime", ""),
            "overview": row.get("overview", ""),
            "cast": row.get("cast", ""),
            "director": row.get("director", ""),
            "similarity_score": round(float(score), 4)

        })

        if len(recommendations) >= limit:
            break

    return recommendations




# ==========================================================
# Get Movie Details
# ==========================================================

def get_movie_details(movie_name: str):
    """
    Returns complete details of a movie.

    Parameters
    ----------
    movie_name : str

    Returns
    -------
    dict | None
    """

    matched_movie = get_close_match(movie_name)

    if matched_movie is None:
        return None

    row = movies[movies["title"] == matched_movie].iloc[0]

    return {

        "movieId": row.get("movieId", ""),

        "title": row.get("title", ""),

        "ml_genres": row.get("ml_genres", ""),

        "tmdb_genres": row.get("tmdb_genres", ""),

        "overview": row.get("overview", ""),

        "cast": row.get("cast", ""),

        "director": row.get("director", ""),

        "runtime": row.get("runtime", ""),

        "vote_average": float(row.get("vote_average", 0)),

        "average_rating": float(row.get("average_rating", 0)),

        "popularity": float(row.get("popularity", 0))

    }
# ==========================================================
# Search Movie
# ==========================================================

def search_movie(movie_name: str):
    """
    Searches movie by title.

    Returns
    -------
    dict | None
    """

    return get_movie_details(movie_name)

# ==========================================================
# Get All Movie Titles
# ==========================================================

def get_all_titles():
    """
    Returns all movie titles.

    Returns
    -------
    list
    """

    return sorted(movies["title"].tolist())

if __name__ == "__main__":

    movie = input("Enter Movie Name: ")

    print("\nMovie Details\n")

    details = get_movie_details(movie)

    if details is None:

        print("Movie not found.")

    else:

        for key, value in details.items():

            print(f"{key:18}: {value}")

# ==========================================================
# Search Movies by Genre
# ==========================================================

def search_by_genre(genre: str, limit: int = 20):
    """
    Returns movies matching the given genre.
    """

    if not genre:
        return []

    genre = genre.lower()

    filtered = movies[
        movies["tmdb_genres"]
        .fillna("")
        .astype(str)
        .str.lower()
        .str.contains(genre, na=False)
    ]

    results = []

    for _, row in filtered.head(limit).iterrows():

        results.append({

            "title": row["title"],

            "tmdb_genres": row["tmdb_genres"],

            "ml_genres": row["ml_genres"],

            "vote_average": row["vote_average"],

            "average_rating": row["average_rating"]

        })

    return results

# ==========================================================
# Top Rated Movies
# ==========================================================

def get_top_rated(limit: int = 20):
    """
    Returns the highest rated movies.
    """

    temp = movies.copy()

    temp["ranking_score"] = (

        temp["vote_average"].fillna(0) * 0.7 +

        temp["average_rating"].fillna(0) * 0.3

    )

    top = temp.sort_values(

        by="ranking_score",

        ascending=False

    ).head(limit)

    results = []

    for _, row in top.iterrows():

        results.append({

            "title": row["title"],

            "tmdb_genres": row["tmdb_genres"],

            "vote_average": row["vote_average"],

            "average_rating": row["average_rating"],

            "ranking_score": round(row["ranking_score"], 2)

        })

    return results

if __name__ == "__main__":

    print("\nTop 5 Movies\n")

    for movie in get_top_rated(5):

        print(movie["title"], "-", movie["ranking_score"])

    print("\nComedy Movies\n")

    comedy = search_by_genre("Comedy", 5)

    for movie in comedy:

        print(movie["title"])
