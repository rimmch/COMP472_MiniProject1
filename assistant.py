"""
SupportAssistant module for the COMP 472 mini-project.

Implements:
  * Knowledge base loading from CSV (pandas)
  * Sentence embedding generation (sentence-transformers)
  * Semantic search using cosine similarity (scikit-learn)
  * Sentiment analysis (Hugging Face transformers pipeline)
  * Escalation logic for strongly negative sentiment
  * Lightweight conversation history
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from transformers import pipeline


@dataclass
class Turn:
    """One round of conversation, kept in the assistant's history."""

    user_message: str
    sentiment_label: str
    sentiment_score: float
    matched_question: str
    answer: str
    similarity: float
    escalated: bool


@dataclass
class Response:
    """Structured response returned by SupportAssistant.respond."""

    sentiment_label: str
    sentiment_score: float
    answer: str
    matched_question: str
    similarity: float
    escalate: bool


class SupportAssistant:
    """AI-powered student support assistant.

    Encapsulates the full pipeline so main.py only needs to drive a chat loop.
    """

    DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"
    # Three-class model (negative / neutral / positive) — better suited to
    # student support questions than the default SST-2 movie-review model.
    DEFAULT_SENTIMENT_MODEL = "cardiffnlp/twitter-roberta-base-sentiment-latest"
    NEGATIVE_CONFIDENCE_THRESHOLD = 0.9

    def __init__(
        self,
        csv_path: str,
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
        sentiment_model: str = DEFAULT_SENTIMENT_MODEL,
    ) -> None:
        self.csv_path = csv_path
        self.questions: List[str] = []
        self.answers: List[str] = []
        self.history: List[Turn] = []
        self._embeddings: Optional[np.ndarray] = None

        self._embedder = SentenceTransformer(embedding_model)
        self._sentiment = pipeline("sentiment-analysis", model=sentiment_model)

        self._load_knowledge_base()
        self._compute_embeddings()

    def _load_knowledge_base(self) -> None:
        if not os.path.isfile(self.csv_path):
            raise FileNotFoundError(f"Knowledge base file not found: {self.csv_path}")

        try:
            df = pd.read_csv(self.csv_path)
        except pd.errors.ParserError as exc:
            raise ValueError(f"Could not parse CSV at {self.csv_path}: {exc}") from exc

        required = {"question", "answer"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(
                f"Knowledge base is missing required columns: {sorted(missing)}"
            )

        df = df.dropna(subset=["question", "answer"]).reset_index(drop=True)
        if df.empty:
            raise ValueError("Knowledge base is empty after dropping blank rows.")

        self.questions = df["question"].astype(str).tolist()
        self.answers = df["answer"].astype(str).tolist()

    def _compute_embeddings(self) -> None:
        self._embeddings = self._embedder.encode(
            self.questions, convert_to_numpy=True, show_progress_bar=False
        )

    def semantic_search(self, query: str) -> Tuple[str, str, float]:
        """Return (matched_question, answer, similarity_score) for the closest KB entry."""
        if self._embeddings is None:
            raise RuntimeError("Embeddings have not been computed.")

        query_embedding = self._embedder.encode(
            [query], convert_to_numpy=True, show_progress_bar=False
        )
        similarities = cosine_similarity(query_embedding, self._embeddings)[0]
        best_index = int(np.argmax(similarities))
        return (
            self.questions[best_index],
            self.answers[best_index],
            float(similarities[best_index]),
        )

    def analyze_sentiment(self, text: str) -> Tuple[str, float]:
        """Return (label, confidence) from the sentiment-analysis pipeline."""
        result = self._sentiment(text)[0]
        return result["label"].upper(), float(result["score"])

    def should_escalate(self, label: str, score: float) -> bool:
        """Strongly negative sentiment triggers escalation to a human advisor."""
        return label.upper() == "NEGATIVE" and score >= self.NEGATIVE_CONFIDENCE_THRESHOLD

    def respond(self, user_message: str) -> Response:
        """Full pipeline: sentiment + retrieval + escalation + history update."""
        if not user_message or not user_message.strip():
            raise ValueError("User message is empty.")

        label, score = self.analyze_sentiment(user_message)
        matched_q, answer, similarity = self.semantic_search(user_message)
        escalate = self.should_escalate(label, score)

        self.history.append(
            Turn(
                user_message=user_message,
                sentiment_label=label,
                sentiment_score=score,
                matched_question=matched_q,
                answer=answer,
                similarity=similarity,
                escalated=escalate,
            )
        )

        return Response(
            sentiment_label=label,
            sentiment_score=score,
            answer=answer,
            matched_question=matched_q,
            similarity=similarity,
            escalate=escalate,
        )

    def conversation_history(self) -> List[Turn]:
        return list(self.history)
