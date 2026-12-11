"""A lightweight local embedding model implementing LangChain's Embeddings
interface via TF-IDF + SVD.

Using a local, dependency-light embedder (instead of an API-based or large
downloaded model) keeps the whole pipeline runnable offline with no API
keys. Swap in HuggingFaceEmbeddings/OpenAIEmbeddings/BedrockEmbeddings by
implementing the same two methods if you need higher-quality retrieval.
"""
from typing import List

import numpy as np
from langchain_core.embeddings import Embeddings
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer


class TfidfEmbeddings(Embeddings):
    def __init__(self, n_components: int = 128):
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.svd = TruncatedSVD(n_components=n_components, random_state=7)
        self._fitted = False

    def fit(self, texts: List[str]) -> None:
        tfidf = self.vectorizer.fit_transform(texts)
        n_components = min(self.svd.n_components, max(1, tfidf.shape[1] - 1), tfidf.shape[0] - 1)
        self.svd = TruncatedSVD(n_components=max(1, n_components), random_state=7)
        self.svd.fit(tfidf)
        self._fitted = True

    def _encode(self, texts: List[str]) -> np.ndarray:
        if not self._fitted:
            self.fit(texts)
        tfidf = self.vectorizer.transform(texts)
        vectors = self.svd.transform(tfidf)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return vectors / norms

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return self._encode(texts).tolist()

    def embed_query(self, text: str) -> List[float]:
        return self._encode([text])[0].tolist()
