
"""
emotion_detection.py
--------------------
Lightweight emotion detection using NRC Emotion Lexicon.
Maps detected emotions to movie genres.
"""

import re
from typing import Dict, List, Tuple
from nrclex import NRCLex


# ==========================================================
# Emotion → Genre Mapping
# ==========================================================

EMOTION_GENRES = {
    "joy": ["Comedy", "Adventure", "Animation", "Family"],
    "sadness": ["Drama", "Romance", "Family"],
    "anger": ["Action", "Thriller", "Crime"],
    "fear": ["Mystery", "Thriller", "Fantasy", "Horror"],
    "love": ["Romance", "Comedy"],
    "surprise": ["Sci-Fi", "Adventure", "Fantasy"],
    "disgust": ["Crime", "Thriller"],
    "neutral": ["Drama", "Adventure"]
}


def preprocess_text(text: str) -> str:
    """Clean user input before emotion detection."""

    text = text.lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"www\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#\w+", "", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def detect_emotion(text: str) -> Tuple[str, float]:
    """Detect the dominant emotion using NRC Emotion Lexicon."""

    if not text.strip():
        raise ValueError("Input text cannot be empty.")

    text = preprocess_text(text)

    if len(text.split()) < 2:
        raise ValueError(
            "Please describe your mood in a little more detail."
        )

    emotion_analyzer = NRCLex(text)
    scores = emotion_analyzer.raw_emotion_scores

    supported_emotions = [
        "joy", "sadness", "anger", "fear",
        "surprise", "disgust", "anticipation", "trust"
    ]

    emotion_scores = {
        emotion: scores.get(emotion, 0)
        for emotion in supported_emotions
    }

    total = sum(emotion_scores.values())

    if total == 0:
        return "neutral", 0.0

    dominant_emotion = max(
        emotion_scores,
        key=emotion_scores.get
    )

    # Map related NRC emotions to existing Moodflix categories.
    if dominant_emotion == "anticipation":
        dominant_emotion = "surprise"
    elif dominant_emotion == "trust":
        dominant_emotion = "love"

    confidence = (
        emotion_scores[max(emotion_scores, key=emotion_scores.get)]
        / total
    )

    return dominant_emotion, confidence


def get_preferred_genres(emotion: str) -> List[str]:
    """Return movie genres associated with the detected emotion."""

    return EMOTION_GENRES.get(emotion, [])


def analyze_mood(text: str) -> Dict:
    """Perform complete mood analysis."""

    emotion, confidence = detect_emotion(text)

    return {
        "emotion": emotion,
        "confidence": round(confidence * 100, 2),
        "genres": get_preferred_genres(emotion)
    }


# ==========================================================
# Testing
# ==========================================================

if __name__ == "__main__":

    test_inputs = [
        "I am very happy and excited today",
        "I feel sad and lonely",
        "I am angry and frustrated",
        "I am scared and worried"
    ]

    for sentence in test_inputs:
        print("\nInput:", sentence)
        print("Result:", analyze_mood(sentence))
