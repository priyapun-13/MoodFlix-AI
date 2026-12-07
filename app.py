"""
app.py
--------------------------------------------------

Mood-Based Movie Recommendation System

Flask Application

"""
from src.tmdb import get_movie_poster
from flask import (
    Flask,
    render_template,
    request
)

from src.hybrid_recommender import hybrid_recommend

app = Flask(__name__)

# ==========================================================
# Home Page
# ==========================================================

@app.route("/")
def home():
    return render_template("index.html")


# ==========================================================
# Recommendation
# ==========================================================

@app.route("/recommend", methods=["POST"])
def recommend_movies():

    mood = request.form.get("mood", "").strip()

    favourite_movie = request.form.get(
        "movie",
        ""
    ).strip()

    if favourite_movie == "":
        favourite_movie = None

    try:

        result = hybrid_recommend(
            user_text=mood,
            favourite_movie=favourite_movie,
            limit=10
        )

        # Fetch poster URLs for recommended movies
        recommendations = result["recommendations"]

        for movie in recommendations:
            movie["poster_url"] = get_movie_poster(
                movie.get("title", "")
            )

        return render_template(

            "results.html",

            emotion=result["emotion"],

            confidence=result["confidence"],

            genres=result["preferred_genres"],

            recommendations=result["recommendations"],

            mood=mood,

            favourite_movie=favourite_movie

        )

    except Exception as e:

        app.logger.exception("Mood recommendation failed")

        return render_template(
            "results.html",
            error=str(e)
        )


# ==========================================================
# Run Application
# ==========================================================

if __name__ == "__main__":
    app.run(
        debug=True,
        host="127.0.0.1",
        port=5000,
        use_reloader=False
    )