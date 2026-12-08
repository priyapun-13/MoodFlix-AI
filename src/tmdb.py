
import requests
import os
from dotenv import load_dotenv

load_dotenv()

READ_ACCESS_TOKEN = os.getenv("TMDB_READ_ACCESS_TOKEN")

BASE_URL = "https://api.themoviedb.org/3"
IMAGE_BASE = "https://image.tmdb.org/t/p/w500"


def get_movie_poster(movie_title):

    if not READ_ACCESS_TOKEN:
        print("TMDb Read Access Token is missing.")
        return None

    url = f"{BASE_URL}/search/movie"

    headers = {
        "accept": "application/json",
        "Authorization": f"Bearer {READ_ACCESS_TOKEN}"
    }

    try:
        response = requests.get(
            url,
            headers=headers,
            params={"query": movie_title},
            timeout=10
        )

        response.raise_for_status()
        data = response.json()

    except requests.RequestException as e:
        print("TMDb Error:", e)
        return None

    results = data.get("results", [])

    if not results:
        print("Movie not found:", movie_title)
        return None

    poster_path = results[0].get("poster_path")

    if poster_path:
        return f"{IMAGE_BASE}{poster_path}"

    print("Poster unavailable:", movie_title)
    return None
