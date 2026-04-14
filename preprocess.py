"""
Text preprocessing module for SMS/Email spam detection.
"""

import string
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

ps = PorterStemmer()


def download_nltk_resources():
    """Download required NLTK resources."""
    resources = [
        ("tokenizers/punkt", "punkt"),
        ("tokenizers/punkt_tab", "punkt_tab"),
        ("corpora/stopwords", "stopwords"),
    ]
    for path, name in resources:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(name, quiet=True)


def transform_text(text: str) -> str:
    """
    Preprocess a raw text message:
      1. Lowercase
      2. Tokenize
      3. Remove non-alphanumeric tokens
      4. Remove stopwords and punctuation
      5. Stem each token
    """
    text = text.lower()
    tokens = nltk.word_tokenize(text)

    # Keep only alphanumeric tokens
    tokens = [t for t in tokens if t.isalnum()]

    stop_words = set(stopwords.words("english"))
    punct = set(string.punctuation)

    # Remove stopwords and punctuation
    tokens = [t for t in tokens if t not in stop_words and t not in punct]

    # Stem
    tokens = [ps.stem(t) for t in tokens]

    return " ".join(tokens)


def extract_features(text: str) -> dict:
    """
    Extract character, word and sentence-level features from raw text.
    These are used for EDA and as supplementary model features.
    """
    num_characters = len(text)
    num_words = len(nltk.word_tokenize(text))
    num_sentences = len(nltk.sent_tokenize(text))
    return {
        "num_characters": num_characters,
        "num_words": num_words,
        "num_sentences": num_sentences,
    }
