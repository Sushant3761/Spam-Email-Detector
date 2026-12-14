"""Streamlit interface for the existing email spam classifier."""

from pathlib import Path
import pickle
import string
from typing import Any

import numpy as np
import streamlit as st
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "spam_detector.keras"
TOKENIZER_PATH = BASE_DIR / "tokenizer.pkl"
MAX_LEN = 100  # Confirmed from the training notebook.
THRESHOLD = 0.5


def clean_email(text: str, stop_words: set[str]) -> str:
    """Apply the notebook's training-time text cleaning in the same order."""
    text = text.replace("Subject", "")
    text = text.translate(str.maketrans("", "", string.punctuation))
    return " ".join(
        word.lower() for word in str(text).split() if word.lower() not in stop_words
    )


@st.cache_resource(show_spinner="Loading the trained model...")
def load_model() -> Any:
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH.name}")
    return tf.keras.models.load_model(MODEL_PATH)


@st.cache_resource(show_spinner=False)
def load_tokenizer() -> Any:
    if not TOKENIZER_PATH.is_file():
        raise FileNotFoundError(f"Tokenizer file not found: {TOKENIZER_PATH.name}")
    with TOKENIZER_PATH.open("rb") as file:
        return pickle.load(file)


@st.cache_resource(show_spinner=False)
def load_stop_words() -> set[str]:
    try:
        from nltk.corpus import stopwords

        return set(stopwords.words("english"))
    except LookupError as exc:
        raise RuntimeError(
            "The NLTK English stopwords corpus is missing. Install it with "
            "`python -m nltk.downloader stopwords` and restart the app."
        ) from exc


def predict_email(text: str, model: Any, tokenizer: Any, stop_words: set[str]) -> tuple[str, float]:
    """Clean and vectorize an email, then return its label and confidence."""
    cleaned_text = clean_email(text, stop_words)
    sequence = tokenizer.texts_to_sequences([cleaned_text])
    padded = pad_sequences(
        sequence, maxlen=MAX_LEN, padding="post", truncating="post"
    )
    spam_probability = float(np.asarray(model.predict(padded, verbose=0)).reshape(-1)[0])
    label = "Spam" if spam_probability >= THRESHOLD else "Ham"
    confidence = spam_probability if label == "Spam" else 1.0 - spam_probability
    return label, confidence


def main() -> None:
    st.set_page_config(page_title="Email Spam Detector", page_icon="📧", layout="centered")
    st.title("📧 Email Spam Detector")
    st.caption("Classify an email using the trained TensorFlow model.")
    st.markdown(
        "Paste an email below. The app applies the text cleaning used during training "
        "and reports the model's predicted class and confidence."
    )

    email_text = st.text_area(
        "Email text", height=240, placeholder="Paste the subject and body of an email..."
    )

    if st.button("Predict", type="primary", use_container_width=True):
        if not email_text.strip():
            st.warning("Enter some email text before predicting.")
            return

        try:
            model = load_model()
            tokenizer = load_tokenizer()
            stop_words = load_stop_words()
            label, confidence = predict_email(email_text, model, tokenizer, stop_words)
        except FileNotFoundError as exc:
            st.error(f"{exc}. Place both trained artifacts beside app.py.")
            return
        except Exception as exc:
            st.error(f"Could not run the prediction: {exc}")
            return

        if label == "Spam":
            st.error("🚨 Likely Spam")
        else:
            st.success("✅ Likely Ham")
        st.metric("Prediction confidence", f"{confidence:.1%}")
        st.progress(confidence)
        st.caption("Confidence is the model probability for the predicted class.")


if __name__ == "__main__":
    main()
