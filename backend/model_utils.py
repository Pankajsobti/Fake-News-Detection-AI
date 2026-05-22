import re
import string
import joblib
import numpy as np

from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

# Load saved model
model = joblib.load("../saved_models/fake_news_model.pkl")

# Load vectorizer
vectorizer = joblib.load("../saved_models/tfidf_vectorizer.pkl")

# Initialize stemmer
stemmer = PorterStemmer()

# Stopwords
stop_words = set(stopwords.words('english'))

def preprocess_text(text):

    text = text.lower()

    text = re.sub(r'https?://\S+|www\.\S+', '', text)

    text = re.sub(r'<.*?>', '', text)

    text = re.sub(r'[^a-zA-Z]', ' ', text)

    text = text.translate(str.maketrans('', '', string.punctuation))

    words = text.split()

    filtered_words = []

    for word in words:
        if word not in stop_words:
            stemmed_word = stemmer.stem(word)
            filtered_words.append(stemmed_word)

    return " ".join(filtered_words)

suspicious_words = [
    "shocking",
    "secret",
    "unbelievable",
    "breaking",
    "alert",
    "warning",
    "conspiracy",
    "scandal",
    "banned",
    "exclusive"
]

def predict_news(news_text):

    processed_text = preprocess_text(news_text)

    vectorized_text = vectorizer.transform([processed_text])

    prediction = model.predict(vectorized_text)

    probability = model.predict_proba(vectorized_text)

    confidence = float(np.max(probability))

    if prediction[0] == 0:
        result = "FAKE NEWS"
        risk_level = "HIGH RISK"
    else:
        result = "REAL NEWS"
        risk_level = "LOW RISK"

    detected_words = []

    lower_text = news_text.lower()

    for word in suspicious_words:
        if word in lower_text:
            detected_words.append(word)

    return {
        "prediction": result,
        "confidence": round(confidence * 100, 2),
        "risk_level": risk_level,
        "suspicious_words": detected_words
    }