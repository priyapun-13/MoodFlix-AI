"""
emotion_detection.py
--------------------

Detects user emotion from text using a Hugging Face Transformer model
and maps emotions to movie genres.

Model:
    j-hartmann/emotion-english-distilroberta-base

Functions:
    detect_emotion()
    get_preferred_genres()
    analyze_mood()
"""

import re
from typing import Dict, List, Tuple

# ==========================================================
# Global Model (Lazy Loading)
# ==========================================================

emotion_classifier = None


def load_model():
    """
    Loads the emotion detection model only once.

    Returns
    -------
    transformers.Pipeline
    """

    global emotion_classifier

    if emotion_classifier is None:

        print("Loading Emotion Detection Model...")

        emotion_classifier = pipeline(
            task="text-classification",
            model="j-hartmann/emotion-english-distilroberta-base",
            top_k=None
        )

        print("Emotion Detection Model Loaded Successfully!")

    return emotion_classifier
def load_model():
    """
    Loads the emotion detection model only once.
    """

    global emotion_classifier

    if emotion_classifier is None:

        print("Loading Emotion Detection Model...")

        # Import only when mood detection is actually requested
        from transformers import pipeline

        emotion_classifier = pipeline(
            task="text-classification",
            model="j-hartmann/emotion-english-distilroberta-base",
            top_k=None
        )

        print("Emotion Detection Model Loaded Successfully!")

    return emotion_classifier

# ==========================================================
# Emotion → Genre Mapping
# ==========================================================

EMOTION_GENRES = {

    "joy": [
        "Comedy",
        "Adventure",
        "Animation",
        "Family"
    ],

    "sadness": [
        "Drama",
        "Romance",
        "Family"
    ],

    "anger": [
        "Action",
        "Thriller",
        "Crime"
    ],

    "fear": [
        "Mystery",
        "Thriller",
        "Fantasy",
        "Horror"
    ],

    "love": [
        "Romance",
        "Comedy"
    ],

    "surprise": [
        "Sci-Fi",
        "Adventure",
        "Fantasy"
    ],

    "disgust": [
        "Crime",
        "Thriller"
    ],

    "neutral": [
        "Drama",
        "Adventure"
    ]
}

# ==========================================================
# Text Preprocessing
# ==========================================================


def preprocess_text(text: str) -> str:
    """
    Cleans user input before emotion prediction.

    Parameters
    ----------
    text : str

    Returns
    -------
    str
    """

    text = text.lower()

    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"www\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#\w+", "", text)

    text = re.sub(r"\s+", " ", text)

    return text.strip()


# ==========================================================
# Detect Emotion
# ==========================================================


def detect_emotion(text: str) -> Tuple[str, float]:
    """
    Detects the dominant emotion.

    Parameters
    ----------
    text : str

    Returns
    -------
    tuple
        (emotion, confidence)
    """

    if not text.strip():
        raise ValueError("Input text cannot be empty.")

    text = preprocess_text(text)

    if len(text.split()) < 2:
        raise ValueError(
            "Please describe your mood in a little more detail."
        )

    classifier = load_model()

    try:

        predictions = classifier(text)[0]

    except Exception as e:
        raise RuntimeError(
            f"Emotion detection failed: {e}"
        )

    predictions = sorted(
        predictions,
        key=lambda x: x["score"],
        reverse=True
    )

    emotion = predictions[0]["label"]
    confidence = predictions[0]["score"]

    # Low confidence fallback
    if confidence < 0.35:
        emotion = "neutral"

    return emotion, confidence


# ==========================================================
# Get Genres
# ==========================================================


def get_preferred_genres(emotion: str) -> List[str]:
    """
    Returns preferred movie genres for an emotion.
    """

    return EMOTION_GENRES.get(emotion, [])


# ==========================================================
# Complete Mood Analysis
# ==========================================================


def analyze_mood(text: str) -> Dict:
    """
    Complete emotion analysis.

    Parameters
    ----------
    text : str

    Returns
    -------
    dict
    """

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

    print("\n========== AI Mood Detector ==========\n")

    while True:

        user_input = input(
            "Describe your mood (type 'exit' to quit): "
        )

        if user_input.lower() == "exit":
            break

        try:

            result = analyze_mood(user_input)

            print("\nDetected Emotion :", result["emotion"])
            print(f"Confidence       : {result['confidence']}%")

            print("Suggested Genres :")

            for genre in result["genres"]:
                print(f"  - {genre}")

            print("-" * 40)

        except Exception as e:

            print("Error:", e)