"""
build_similarity.py
-------------------
"""

import os
import joblib
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ==========================================================
# Project Paths
# ==========================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(
    BASE_DIR,
    "data",
    "merged_movies.csv"
)

MODEL_DIR = os.path.join(
    BASE_DIR,
    "models"
)

SIMILARITY_PATH = os.path.join(
    MODEL_DIR,
    "similarity.pkl"
)

VECTORIZER_PATH = os.path.join(
    MODEL_DIR,
    "vectorizer.pkl"
)

# ==========================================================
# Load Dataset
# ==========================================================

print("=" * 60)
print("Loading cleaned movie dataset...")
print("=" * 60)

movies = pd.read_csv(DATA_PATH)

print(f"Movies Loaded : {len(movies)}")


# ==========================================================
# Keep Required Columns
# ==========================================================

required_columns = [
    "title",
    "tags"
]

for col in required_columns:

    if col not in movies.columns:
        raise ValueError(f"Missing column : {col}")


# ==========================================================
# Clean Tags
# ==========================================================

movies["tags"] = (
    movies["overview"].fillna("") + " " +
    movies["keywords"].fillna("") + " " +
    movies["cast"].fillna("") + " " +
    movies["director"].fillna("") + " " +
    movies["tmdb_genres"].fillna("") + " " +
    movies["ml_genres"].fillna("")
)

movies["tags"] = (
    movies["tags"]
    .str.lower()
    .str.replace(",", " ", regex=False)
    .str.replace("|", " ", regex=False)
    .str.replace(r"\s+", " ", regex=True)
    .str.strip()
)
print("Empty tags:", (movies["tags"] == "").sum())
print(f"Movies After Cleaning : {len(movies)}")

print("Rows after loading:", len(movies))

print("Missing tags:", movies["tags"].isna().sum())

print("Empty tags:", (movies["tags"].str.strip() == "").sum())

print("Duplicate titles:", movies["title"].duplicated().sum())

# ==========================================================
# TF-IDF Vectorizer
# ==========================================================

print("\nCreating TF-IDF vectors...")

vectorizer = TfidfVectorizer(

    stop_words="english",

    max_features=10000,

    ngram_range=(1,2)

)

feature_vectors = vectorizer.fit_transform(
    movies["tags"]
)

print("Feature Vector Shape :", feature_vectors.shape)


# ==========================================================
# Cosine Similarity
# ==========================================================

print("\nCalculating similarity matrix...")

similarity = cosine_similarity(feature_vectors)

print("Similarity Shape :", similarity.shape)


# ==========================================================
# Validation
# ==========================================================

if len(movies) != similarity.shape[0]:

    raise ValueError(

        "Dataset and similarity matrix size mismatch."

    )

print("\nValidation Passed")


# ==========================================================
# Save Models
# ==========================================================

os.makedirs(MODEL_DIR, exist_ok=True)

joblib.dump(

    similarity,

    SIMILARITY_PATH

)

joblib.dump(

    vectorizer,

    VECTORIZER_PATH

)

print("\nFiles Saved Successfully")

print(SIMILARITY_PATH)

print(VECTORIZER_PATH)

print("\nDone.")