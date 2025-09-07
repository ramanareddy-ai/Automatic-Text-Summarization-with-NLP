"""
text_summarizer
=================

This module implements a simple extractive text summarizer based on the
TextRank algorithm.  It uses TF–IDF to represent sentences and a
PageRank‑like algorithm to score them.  The summarizer does not rely on
external corpora; a static stop‑word list is included for filtering
common words.
"""

from __future__ import annotations

import re
from typing import Iterable, List, Sequence, Set

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def _default_stop_words() -> Set[str]:
    """Return a set of common English stop words.

    The list is adapted from the NLTK English stop‑word corpus.  A static list
    is used so that no external downloads are required.
    """
    return {
        "i", "me", "my", "myself", "we", "our", "ours", "ourselves",
        "you", "your", "yours", "yourself", "yourselves", "he", "him",
        "his", "himself", "she", "her", "hers", "herself", "it", "its",
        "itself", "they", "them", "their", "theirs", "themselves", "what",
        "which", "who", "whom", "this", "that", "these", "those", "am",
        "is", "are", "was", "were", "be", "been", "being", "have", "has",
        "had", "having", "do", "does", "did", "doing", "a", "an", "the",
        "and", "but", "if", "or", "because", "as", "until", "while", "of",
        "at", "by", "for", "with", "about", "against", "between", "into",
        "through", "during", "before", "after", "above", "below", "to",
        "from", "up", "down", "in", "out", "on", "off", "over", "under",
        "again", "further", "then", "once", "here", "there", "when",
        "where", "why", "how", "all", "any", "both", "each", "few", "more",
        "most", "other", "some", "such", "no", "nor", "not", "only", "own",
        "same", "so", "than", "too", "very", "s", "t", "can", "will",
        "just", "don", "should", "now"
    }


class TextRankSummarizer:
    """Extractive text summariser using a TextRank‑like algorithm."""

    def __init__(self, stop_words: Iterable[str] | None = None) -> None:
        if stop_words is None:
            self.stop_words: Set[str] = _default_stop_words()
        else:
            self.stop_words = set(stop_words)

    @staticmethod
    def _split_into_sentences(text: str) -> List[str]:
        """Split text into sentences using simple punctuation heuristics.

        Args:
            text: A string containing one or more sentences.

        Returns:
            A list of non‑empty sentences with leading and trailing whitespace removed.
        """
        # Use a regular expression that looks for punctuation followed by whitespace
        # to split the text.  This is a simple heuristic and may not handle
        # all edge cases but works reasonably well for demonstration purposes.
        # We avoid using external libraries for sentence segmentation.
        pattern = re.compile(r"(?<=[.!?])\s+")
        raw_sentences = pattern.split(text.strip())
        sentences = [s.strip() for s in raw_sentences if s.strip()]
        return sentences

    def _build_similarity_matrix(self, sentences: Sequence[str]) -> np.ndarray:
        """Compute a row‑normalised sentence similarity matrix.

        Each sentence is converted into a TF–IDF vector and cosine similarity
        between all pairs of sentences is computed.  The diagonal of the
        similarity matrix is set to zero to avoid self‑loops.  Each row is
        normalised to sum to one; zero rows are replaced with a uniform
        distribution across all sentences.

        Args:
            sentences: A sequence of sentences from the document.

        Returns:
            A 2‑D NumPy array of shape (n_sentences, n_sentences) where each
            entry represents the probability of transitioning from one sentence
            to another based on their similarity.
        """
        n = len(sentences)
        if n == 0:
            return np.zeros((0, 0), dtype=float)

        # Use TF–IDF representation; provide stop words as a list to the vectoriser
        vectorizer = TfidfVectorizer(stop_words=list(self.stop_words))
        tfidf_matrix = vectorizer.fit_transform(sentences)
        similarity = cosine_similarity(tfidf_matrix)

        # Remove self similarity by zeroing the diagonal
        np.fill_diagonal(similarity, 0.0)

        # Row normalise; avoid divide by zero for rows that sum to zero
        row_sums = similarity.sum(axis=1)
        normalized = np.zeros_like(similarity)
        for i in range(n):
            if row_sums[i] == 0:
                # If a sentence is isolated (no similarity with any other),
                # distribute its probability mass uniformly across all sentences
                normalized[i] = 1.0 / n
            else:
                normalized[i] = similarity[i] / row_sums[i]
        return normalized

    @staticmethod
    def _pagerank(transition_matrix: np.ndarray, damping: float = 0.85, eps: float = 1e-5) -> np.ndarray:
        """Compute PageRank scores for nodes in a stochastic graph.

        A power‑iteration method is used to compute the stationary distribution
        of the Markov chain defined by the transition matrix.  The damping
        factor introduces a probability of randomly jumping to any node to
        guarantee convergence.

        Args:
            transition_matrix: A row‑normalised square matrix defining the
                probability of moving from one node to another.
            damping: The damping factor (typically 0.85).
            eps: Convergence tolerance for the L2 norm of the PageRank vector.

        Returns:
            A 1‑D NumPy array containing the PageRank scores for each node.
        """
        n = transition_matrix.shape[0]
        if n == 0:
            return np.array([])
        pr = np.full(n, 1.0 / n)
        # Create a teleportation vector
        teleport = np.full(n, 1.0 / n)
        # Power iteration
        delta = np.inf
        while delta > eps:
            new_pr = (1.0 - damping) * teleport + damping * transition_matrix.T.dot(pr)
            delta = np.linalg.norm(new_pr - pr, 1)  # use L1 norm for convergence check
            pr = new_pr
        return pr

    def summarize(self, text: str, top_n: int = 3) -> List[str]:
        """Generate an extractive summary containing the top ranked sentences.

        Args:
            text: The input document to summarise.
            top_n: The number of sentences to include in the summary.

        Returns:
            A list of the most important sentences, in the order they appear
            in the original document.  If the document contains fewer than
            `top_n` sentences, all sentences are returned.
        """
        sentences = self._split_into_sentences(text)
        if not sentences or top_n <= 0:
            return []
        if len(sentences) <= top_n:
            return sentences
        matrix = self._build_similarity_matrix(sentences)
        scores = self._pagerank(matrix)
        # Select indices of top scored sentences
        top_indices = np.argsort(scores)[-top_n:][::-1]
        # Preserve original order of sentences in the summary
        ordered = sorted(top_indices)
        return [sentences[i] for i in ordered]


__all__ = ["TextRankSummarizer"]