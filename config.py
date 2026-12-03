import os
from dotenv import load_dotenv

load_dotenv()


class Config:
    SECRET_KEY = os.environ.get("SECRET_KEY") or "movie-recommendation-secret"

    DATA_FOLDER = "data"
    MODEL_FOLDER = "models"

    TMDB_API_KEY = os.environ.get("TMDB_API_KEY", "")