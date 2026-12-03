"""
hybrid_recommender.py
------------------------------------------------

Hybrid Movie Recommendation System

Combines:
1. Emotion Detection
2. Content-Based Recommendation
3. Genre-Based Filtering
4. Hybrid Scoring

Author: Priya Pun
"""

from src.emotion_detection import analyze_mood

from src.recommender import (
    recommend,
    search_by_genre,
)


# ==========================================================
# Hybrid Recommendation
# ==========================================================

def hybrid_recommend(
    user_text: str,
    favourite_movie: str = None,
    limit: int = 10
):
    """
    Hybrid Movie Recommendation

    Parameters
    ----------
    user_text : str
        User's mood description.

    favourite_movie : str
        Favourite movie (optional).

    limit : int
        Number of movies to return.

    Returns
    -------
    dict
    """

    # ----------------------------------------
    # Detect Emotion
    # ----------------------------------------

    mood = analyze_mood(user_text)

    emotion = mood["emotion"]
    confidence = mood["confidence"]
    preferred_genres = mood["genres"]

    recommendations = []

    # ----------------------------------------
    # Recommendation Source
    # ----------------------------------------

    if favourite_movie:

        recommendations = recommend(
            favourite_movie,
            limit=30
        )

    else:

        for genre in preferred_genres:

            movies = search_by_genre(
                genre,
                limit=10
            )

            recommendations.extend(movies)

    # ----------------------------------------
    # Hybrid Scoring
    # ----------------------------------------

    ranked_movies = []

    seen_titles = set()

    for movie in recommendations:

        title = movie.get("title", "")

        if title in seen_titles:
            continue

        seen_titles.add(title)

        genres = str(
            movie.get("tmdb_genres", "")
        ).lower()

        similarity_score = float(
            movie.get("similarity_score", 0)
        )

        vote_average = float(
            movie.get("vote_average", 0)
        )

        average_rating = float(
            movie.get("average_rating", 0)
        )

        popularity = float(
            movie.get("popularity", 0)
        )

        # -----------------------------
        # Genre Matching
        # -----------------------------

        matched_genres = 0

        for genre in preferred_genres:

            if genre.lower() in genres:
                matched_genres += 1

        # -----------------------------
        # Hybrid Score
        # -----------------------------

        hybrid_score = (

            similarity_score * 60 +

            matched_genres * 25 +

            vote_average * 2+

            average_rating * 3+

            popularity * 0.02

        )

        movie["hybrid_score"] = round(
            hybrid_score,
            2
        )

        ranked_movies.append(movie)

    # ----------------------------------------
    # Sort Movies
    # ----------------------------------------

    ranked_movies.sort(

        key=lambda x: x["hybrid_score"],

        reverse=True

    )

    # ----------------------------------------
    # Return Result
    # ----------------------------------------

    return {

        "emotion": emotion,

        "confidence": confidence,

        "preferred_genres": preferred_genres,

        "recommendations": ranked_movies[:limit]

    }


# ==========================================================
# Testing
# ==========================================================

if __name__ == "__main__":

    print("=" * 60)
    print("Hybrid Movie Recommendation System")
    print("=" * 60)

    mood = input("\nHow are you feeling today?\n> ")

    movie = input(
        "\nFavourite Movie (optional):\n> "
    ).strip()

    if movie == "":
        movie = None

    result = hybrid_recommend(

        user_text=mood,

        favourite_movie=movie,

        limit=10

    )

    print("\nDetected Emotion")
    print("----------------")

    print(result["emotion"])

    print("\nConfidence")
    print("----------")

    print(f"{result['confidence']}%")

    print("\nPreferred Genres")
    print("----------------")

    print(", ".join(result["preferred_genres"]))

    print("\nRecommended Movies")
    print("------------------")

    for i, movie in enumerate(

        result["recommendations"],

        start=1

    ):

        print(f"\n{i}. {movie['title']}")

        print("Genres :", movie.get("tmdb_genres", ""))

        print(
            "TMDB Rating :",
            movie.get("vote_average", 0)
        )

        print(
            "User Rating :",
            movie.get("average_rating", 0)
        )

        print(
            "Hybrid Score :",
            movie.get("hybrid_score", 0)
        )