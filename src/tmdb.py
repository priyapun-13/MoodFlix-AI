
import requests
import os
from dotenv import load_dotenv

load_dotenv()

# Support either TMDb API key or Read Access Token
TMDB_API_KEY = os.getenv("TMDB_API_KEY")
READ_ACCESS_TOKEN = os.getenv("TMDB_READ_ACCESS_TOKEN")

BASE_URL = "https://api.themoviedb.org/3"
IMAGE_BASE = "https://image.tmdb.org/t/p/w500"


def get_movie_poster(movie_title):

    url = f"{BASE_URL}/search/movie"

    headers = {
        "accept": "application/json"
    }

    params = {"query": movie_title}

    if READ_ACCESS_TOKEN:
        headers["Authorization"] = f"Bearer {READ_ACCESS_TOKEN}"
    elif TMDB_API_KEY:
        params["api_key"] = TMDB_API_KEY
    else:
        print("TMDb credentials are missing.")
        return None

    try:
        response = requests.get(
            url,
            headers=headers,
            params=params,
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


if __name__ == "__main__":
    poster = get_movie_poster("Mean Girls")
    print("Poster URL:", poster)
